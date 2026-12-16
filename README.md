# Heimdall backend

The assistant behind the Heimdall screen. It receives a message, a clinical form and/or a mammogram for one patient,
runs the clinical risk and mammogram services, and writes a short answer for the **doctor or the clinic
secretary**: where the patient stands and what is still missing from her record. It never talks about models or
statistics, and it never gives medical advice.

```
UI ──POST /api/chat──► backend (:8000) ──► risk service  (:8001)  BCSC_Risk_Estimation
                            │          └─► mammo service (:8002)  mammogram-cancer-classifier
                            └──► Groq LLM (writes the answer; optional)
```

## How one turn works

1. **Attached data runs first, without the LLM.** A form goes to the risk service (plus a second call for the
   reference at the same age), an image to the mammogram service; both at once when both are attached.
   Form values are used exactly as entered.
2. **Findings.** `app/findings.py` turns raw service output into patient facts in plain words (risk %, compared
   with the reference for her age, what is recorded and what is not, above/below the alert threshold, whether an
   area is marked). Model names, calibration, validation figures and internal fields never leave this step.
3. **Status.** From the latest findings of the patient: *above the line* (mammogram above its threshold),
   *near the line* (clinical risk above the same-age reference), *below the line*, or *no results yet*. The UI uses
   the same rules.
4. **Answer.** The LLM writes the reply from the findings (`app/prompts.py`): the status, up to four short lines,
   under 90 words, in Arabic or English. Typed questions may let the LLM run an operation itself.
5. **Without the LLM** (no key, rate limit, outage) the same findings give a fixed-wording report, so a form or an
   image always gets a written answer.

## Layout

| File | Job |
| --- | --- |
| `app/main.py` | HTTP routes, upload checks |
| `app/agent.py` | one turn: run operations, ask the LLM, fall back |
| `app/tools.py` | the two operations as the LLM sees them, and how they run |
| `app/services.py` | HTTP clients for the two model services (+ `MOCK_TOOLS`) |
| `app/findings.py` | raw results → patient facts, status, fixed-wording report |
| `app/prompts.py` | everything the LLM is told |
| `app/llm.py` | Groq client, key rotation, safe logging |
| `app/keys.py` | the Groq keys: up to 10 from the screen, saved, rested or set aside |
| `app/schemas.py` | the 11 clinical inputs and their names in English and Arabic |
| `app/sessions.py`, `app/config.py` | per-patient memory (saved to `data/patients.json`), settings |
| `app/auth.py`, `app/team.py` | the optional login, the Contributors page |
| `app/music.py` | the welcome music of the public pages (files in `data/music/`) |
| `app/demo.py`, `app/demo_day.json` | the demo day |

## Groq keys

Keys come from the UI's Settings screen (up to 10, saved in `data/groq_keys.json`, git-ignored) plus `GROQ_API_KEY`
from `.env` as the last fallback. One key is used until Groq says it reached its limit (429); then the next ready key
is used at once, and the first one rests for as long as Groq asks. A key Groq rejects (401/403) is set aside until a
restart. Only when every key is resting does the backend wait (twice, at most 10 s), then it answers with the
fixed-wording report. The full key is never sent back to the screen and is masked in the logs. The key endpoints
answer only requests from this computer unless `SETTINGS_FROM_NETWORK=1`. The key file is plain text: anyone who can
read the backend folder can read the keys.

## API

`POST /api/chat` (multipart): `sessionId` (the patient id), `message`, `clinical` (JSON, the 11 fields), `image`
(DICOM/PNG/JPG), `language` (`ar`|`en`, optional).

```json
{ "sessionId": "...", "text": "...", "language": "en",
  "status": {"level": "above", "en": "Above the line: needs the doctor's review.", "ar": "..."},
  "results": [ {"tool": "clinical_risk", "status": "completed", "data": {"weighted_average": 0.0072, "age_reference": 0.005, "inputs": {...}, "notes": [...]}},
               {"tool": "mammography", "status": "completed", "data": {"probability": 0.031, "decision": true, "threshold": 0.0144,
                                                                  "box_normalized": [x1,y1,x2,y2], "preview": "data:image/jpeg;base64,..."}} ],
  "error": "rate_limit" }
```
`error` appears only when the LLM step failed; `text` is then the fixed-wording report. `GET/POST/DELETE /api/settings/keys` list (masked), add (`{"key": "gsk_..."}`, checked with Groq first) and remove keys.
`DELETE /api/patients/{id}` forgets a patient (memory and the saved copy). `POST/DELETE /api/demo` loads or removes the
demo day: nine made-up patients from `app/demo_day.json`, with results recorded from the real services; their mammograms
are shown only if `data/demo/demo-N.jpg` exist.
`GET /api/health` shows
whether the key is set and whether each service is reachable.

## Run

The Heimdall launcher starts everything. Alone: `pip install -r requirements.txt`, copy `.env.example` to `.env`,
then `uvicorn app.main:app --port 8000`. `MOCK_TOOLS=1` returns canned results (no models needed).

## Check

```
pytest                              # 136 tests; Groq and the services are faked
python scripts/prompt_check.py      # real Groq answers for 7 scenarios, flags forbidden words (needs GROQ_API_KEY)
```

## Limits

* The latest results of each patient are saved in `data/patients.json` as plain text, so they survive a restart; the
  conversation does not.
* The login is one shared account and off by default (`HIMDAL_AUTH_USER`, `HIMDAL_AUTH_HASH`). Without it anyone who can
  reach port 8000 can use the app; keep it on the clinic computer or a trusted network.
* The "no advice, no model talk" rules live in the prompt, with a code check for advice and diagnosis wording behind it;
  `prompt_check.py` catches forbidden words, not tone.
  Read real answers before a demonstration.
* Research/demo only. Not a medical device.
