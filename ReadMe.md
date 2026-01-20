# GitHub Repo Resume KB Reporter (Gemini + GitHub API)

Generate an **exhaustive, resume-ready knowledge base report** for a GitHub user/org by scanning each repo’s:
- README (excerpted)
- dependency/manifest files (package.json, requirements.txt, pom.xml, etc.)
- a small set of source files (light keyword/import detection)
- GitHub language metadata

Then it uses **Google Gemini (google-genai)** to produce **fact-only** project summaries and tech stacks.

The output is printed as a Markdown-ish report (one block per repo), suitable for pasting into a resume/portfolio KB.

---

## What it produces

For each repository:

- **Goal** (1 sentence)
- **Description** (2–3 sentences, evidence-based)
- **Tech stack** (ONLY items detected from repo evidence; no hallucinated tech)

Example block:

```

my-repo :

* Goal : ...
* Description : ...
* Tech stack : Python, FastAPI, Docker, GitHub Actions

````

---

## Requirements

- Python **3.8+** (recommended: 3.10+)
- A Gemini Developer API key (environment variable)
- Optional: GitHub token for better rate limits

Install Python deps:

```bash
pip install -r requirements.txt
````

---

## Authentication / Environment variables

### Gemini

Set your Gemini API key:

```bash
export GEMINI_API_KEY="YOUR_KEY"
```

The `google-genai` SDK also commonly recognizes `GOOGLE_API_KEY`, but this script mentions `GEMINI_API_KEY`.
If your key is set under `GOOGLE_API_KEY`, it often still works—if not, set `GEMINI_API_KEY`.

### GitHub (optional but strongly recommended)

Without a GitHub token, you’ll hit stricter rate limits.

```bash
export GITHUB_TOKEN="ghp_..."
```

---

## Run instructions

### Basic usage

```bash
python github_repo_resume_kb.py GalexyBrain > report.md
```

This:

1. Fetches repos for the username/org
2. Builds evidence per repo (README, manifests, scan)
3. Calls Gemini in batches
4. Prints the final report to stdout (redirected to `report.md`)

### Run without redirect (prints to terminal)

```bash
python github_repo_resume_kb.py GalexyBrain
```

### Make it executable (optional)

```bash
chmod +x github_repo_resume_kb.py
./github_repo_resume_kb.py GalexyBrain > report.md
```

---

## Options / Flags

### Choose model

```bash
python github_repo_resume_kb.py GalexyBrain --model gemini-2.5-flash
```

You can also set a default via env var:

```bash
export GEMINI_MODEL="gemini-2.5-flash"
python github_repo_resume_kb.py GalexyBrain
```

### Control batch size (Gemini calls)

Defaults to `6`. Increase if you want fewer API calls; decrease if you hit payload limits.

```bash
python github_repo_resume_kb.py GalexyBrain --batch-size 4
```

### Skip forks

```bash
python github_repo_resume_kb.py GalexyBrain --skip-forks
```

### Cache control

By default, results are cached in:

* `.repo_kb_cache.json`

So re-runs avoid regenerating summaries for repos already processed.

Use a custom cache path:

```bash
python github_repo_resume_kb.py GalexyBrain --cache /tmp/repo_cache.json
```

Force regeneration (ignore cache):

```bash
python github_repo_resume_kb.py GalexyBrain --force > report.md
```

---

## How evidence is collected (high level)

For each repo, the script:

1. Uses GitHub API to fetch:

   * repo list
   * languages breakdown
   * README (decoded)
   * git tree (recursive paths)
2. Selects “key files” like:

   * `package.json`, `requirements.txt`, `pyproject.toml`, `pom.xml`, `Dockerfile`, `docker-compose.yml`, etc.
   * `.github/workflows/*.yml` (GitHub Actions signal)
3. Parses/scans those files to build an **allowed tech stack**
4. Scans up to ~20 source files (py/js/ts/java) for lightweight framework/import hints
5. Sends a compact evidence JSON payload to Gemini with strict rules:

   * No invented claims/metrics
   * Tech stack must be a subset of evidence-derived stack
   * If evidence is thin, it should say so

---

## Output details

* Output is **printed in repo name order**.
* Each repo is a small block with:

  * Goal
  * Description
  * Tech stack (comma-separated)

If a repo has insufficient evidence, you’ll see something like:

* “Project goal not clearly stated in available evidence.”
* “Not specified (insufficient evidence in repo files).”

---

## Troubleshooting

### 1) GitHub rate limiting / 403 errors

* Set `GITHUB_TOKEN` to improve rate limits.
* The script already retries and respects the `X-RateLimit-Reset` header (best-effort).

### 2) Gemini returns invalid JSON

If Gemini output is malformed (rare, but can happen), the script raises:
`RuntimeError("Gemini returned an invalid JSON response (unexpected).")`

Fixes:

* Reduce `--batch-size`
* Try a different model
* Re-run with `--force` after adjusting

### 3) Missing README or manifests

Some repos won’t have README/manifest files; the script will still:

* use GitHub language metadata
* scan a handful of source files (if present)
  But summaries will be more cautious.

### 4) Private repos

This script uses `/users/:username/repos`, which typically returns public repos only unless authenticated and allowed.

---

## Security / Privacy notes

* Repo content is fetched from GitHub APIs.
* Evidence snippets are sent to Gemini to generate summaries.
* Don’t run this on repositories containing secrets.
* Keep your API keys out of source control.