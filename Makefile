train:
	PYTHONPATH=src python3 scripts/train_model.py

reports:
	PYTHONPATH=src python3 scripts/generate_reports.py

app:
	PYTHONPATH=src streamlit run app/streamlit_app.py

api:
	PYTHONPATH=src uvicorn api.main:app --reload

test:
	PYTHONPATH=src pytest -q
