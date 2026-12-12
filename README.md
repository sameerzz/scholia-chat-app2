# ToolLoop Research API

Bounded multi-tool research chat API using OpenAI (`gpt-5-mini` by default, configurable via `OPENAI_MODEL`) with **DuckDuckGo Search**, **Wikipedia**, **ArXiv**, and **PubMed** tools (max 3 tool calls per question).

## Deploy to Vercel

### Option A: Vercel CLI
```bash
npm i -g vercel
vercel
vercel env add OPENAI_API_KEY
# Optional if you want to override gpt-5-mini:
# vercel env add OPENAI_MODEL
vercel --prod
```

### Option B: GitHub → Vercel Dashboard
1. Push this repository to GitHub.
2. Import the repository at [vercel.com/new](https://vercel.com/new).
3. Add **Environment Variables**:
   - `OPENAI_API_KEY`: your OpenAI API key
   - `OPENAI_MODEL` *(optional)*: e.g. `gpt-4o-mini` (defaults to `gpt-5-mini`)
4. Click **Deploy**.

`vercel.json` is preconfigured to route all paths (`/`, `/docs`, `/openapi.json`, `/api/chat`, `/api/query`, `/api/history`, `/api/tools/run`, `/api/health`) to the serverless function at `api/index.ts` with a 60-second timeout.

## Call from Python (`requests`)

```python
import requests

BASE_URL = "https://your-project.vercel.app"
chat_history = []

while True:
    user_message = input("Please enter your message: ").strip()
    if user_message.lower() in ("exit", "stop", "break"):
        break

    res = requests.post(
        f"{BASE_URL}/api/chat",
        json={
            "query": user_message,
            "chat_history": chat_history,  # keeps multi-turn memory across serverless cold starts
            # "model": "gpt-4o-mini",      # optional per-request model override
        },
        timeout=60,
    )
    res.raise_for_status()
    data = res.json()
    chat_history = data["chat_history"]
    print("\n" + data["answer"] + "\n")
```

## Run Locally

```bash
cp .env.example .env
# Edit .env and set OPENAI_API_KEY
npm install
npm run dev
```

Open `http://localhost:3000/docs` for endpoint docs or `http://localhost:3000/api/health` for status.
