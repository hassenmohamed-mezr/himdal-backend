# HIMDAL backend

The chat agent of HIMDAL: receives the doctor's message (+ clinical form and/or mammogram), lets a Groq LLM choose
the right HIMDAL operation, runs it, and has the LLM **report** the results (no opinions, no diagnosis, Arabic or English).

```
UI (Heimdall_UI) ──POST /api/chat──► backend (this repo, :8000) ──Groq tool calling──► LLM
                                         ├─ estimate_clinical_risk ─► risk service   (:8001)  bcsc-clinical-risk-research
                                         └─ analyze_mammogram      ─► mammo service  (:8002)  mammogram-cancer-classifier
```
The two tools run as separate processes because both repos have a top-level `src` package and different dependency
versions (scikit-learn vs PyTorch). The backend only talks HTTP to them.

## Setup
```
pip install -r requirements.txt
copy .env.example .env        # Windows   (Linux/macOS: cp)
# edit .env  ->  GROQ_API_KEY=gsk_...
uvicorn app.main:app --port 8000
```
Where things are configured: `.env` (API key, model, service URLs) -> `app/config.py` (defaults) ·
wording of the agent -> `app/prompts.py` · tool definitions the LLM sees -> `app/tools.py` (`TOOL_SPECS`).

## Run everything
```
# 1) clinical risk service   (in bcsc-clinical-risk-research, with api/risk_api.py from this package)
uvicorn api.risk_api:app --port 8001
# 2) mammography service     (in mammogram-cancer-classifier; needs weights/himdal_mammo_bundle.pt, see its README)
uvicorn api.mammo_api:app --port 8002
# 3) backend
uvicorn app.main:app --port 8000
# 4) UI: in Heimdall_UI/js/api.js set USE_MOCK=false and API_BASE_URL='http://127.0.0.1:8000', then
python -m http.server 5500    # open http://localhost:5500   (or set UI_DIR in .env to serve it from :8000)
```
No models yet? `MOCK_TOOLS=1` returns canned tool results so you can test the UI + LLM wording.

## API
`POST /api/chat` (multipart): `sessionId`, `message`, `clinical` (JSON, the 11 fields), `image` (DICOM/PNG/JPG), `language` (`ar`|`en`, optional)
```json
{ "sessionId": "...", "text": "...", "language": "ar",
  "results": [ {"tool": "clinical_risk", "status": "completed", "data": {"risk_1y": 0.64, "weighted_average": 0.0064, "models": {...}, "inputs": {...}}},
               {"tool": "mammography",   "status": "completed", "data": {"probability": 0.031, "decision": true, "threshold": 0.0144, "threshold_name": "balanced",
                                                                   "box_normalized": [x1,y1,x2,y2], "preview": "data:image/jpeg;base64,...", "disclaimer": "..."}} ] }
```
`GET /api/health` shows whether the key is set and whether each tool service is reachable.

## How the agent behaves
* A submitted form or attached image forces the first LLM step to be a tool call (`tool_choice=required`); chit-chat runs no tool.
* Form values are passed to the tool **verbatim**; the LLM cannot change patient data. Values typed in chat are validated twice (here and by the tool).
* The LLM never receives images/base64. It receives small JSON results (percentages, threshold, validation figures).
* Same operation + same arguments runs once per turn; at most `MAX_TOOL_ROUNDS` LLM rounds.
* If Groq fails after a tool ran, the cards are still returned with a short message and `"error"`.
* Answers follow Result / Evidence / Limits (النتيجة / الإثبات / حدود النتيجة), spoken as "HIMDAL", without opinions or recommendations.

## Tests
`pytest` (20 tests; Groq and the tool services are faked, no key or models needed).

## Known limits
* Sessions live in memory (restart = new conversations). No login, no per-user quotas yet.
* The "no opinions" rule is enforced by the prompt, not by a filter; check real conversations before a demo.
* Research/demo only. Not a medical device.
