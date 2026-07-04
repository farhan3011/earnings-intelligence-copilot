# Local Setup

## 1. Prerequisites
- Python 3.10+
- PostgreSQL 14+ installed locally (with the `pgvector` extension available)

**Installing Postgres + pgvector:**
- macOS: `brew install postgresql@16` then `brew install pgvector`
- Ubuntu/Debian: `sudo apt install postgresql postgresql-contrib` then follow https://github.com/pgvector/pgvector#installation for the extension
- Windows: easiest path is Postgres.app equivalent or WSL2 + the Ubuntu instructions above

## 2. Project setup

```bash
mkdir earnings-copilot && cd earnings-copilot
python3 -m venv venv
source venv/bin/activate   # on Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Copy `requirements.txt` (given separately) into the folder before running the pip install.

## 3. Database setup

```bash
# Start postgres if not already running (varies by OS)
createdb earnings_copilot

psql earnings_copilot -c "CREATE EXTENSION IF NOT EXISTS vector;"
```

## 4. Environment variables

Create a `.env` file in the project root:

```
DATABASE_URL=postgresql://localhost/earnings_copilot
GEMINI_API_KEY=your_key_here
SEC_USER_AGENT=YourName your_email@example.com
```

The `SEC_USER_AGENT` is required by SEC EDGAR's API — they require a real identifying User-Agent header (name + email) on every request. Just put your actual name and email here; it's not a secret, it's how EDGAR tracks API usage per their fair-access policy.

## 5. Folder structure

```
earnings-copilot/
├── .env
├── requirements.txt
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── edgar_client.py      # Week 1: EDGAR API wrapper
│   ├── ingest.py            # Week 1: pulls filings, stores in DB
│   ├── db.py                # Week 1: Postgres schema + connection
│   ├── chunking.py          # Week 1: chunk + embed filing text
│   ├── agents/              # Week 2
│   └── eval/                # Week 3
├── data/
│   └── raw/                 # cached raw filing downloads
└── notebooks/
```

## 6. Run order for Week 1

```bash
python -m src.db          # creates tables
python -m src.ingest      # pulls filings for your ticker list
```

We'll build each of these files next.
