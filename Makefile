.PHONY: install ingest run

# Create the venv and install dependencies.
install:
	python3 -m venv .venv && . .venv/bin/activate && pip install -U pip && pip install -r requirements.txt

# One-time: chunk, embed, and load the book into Supabase.
# Requires data/raw/harrypotter.pdf and GEMINI_API_KEY + SUPABASE_* in .env.
ingest:
	. .venv/bin/activate && python3 -m src.hprag.ingestion.embed_and_load

# Launch the app locally at http://localhost:8501
run:
	. .venv/bin/activate && streamlit run app/streamlit_app.py
