# RetailGuard AI — Submission Checklist

- [x] Phase 1 pipeline verified (`python src/run_pipeline.py`)
- [x] Phases 2 & 3 pipeline verified (`python src/run_advanced.py --phase all --forecast`)
- [x] All backend & frontend automated tests passing (`test_core_logic.py`, `test_decision_engine.py`, `test_business_intelligence.py`, `test_frontend.py`)
- [x] `app.py` launches cleanly (`python -m streamlit run app.py`)
- [x] `.gitignore` excludes `.venv/`, `.env`, `.streamlit/secrets.toml`, `online_retail_II (2)/`, and large binary caches (`data/processed/*.pkl`, `data/processed/*.parquet`)
- [x] `README.md` finalized with Mermaid diagram, actual results, limitations, and deployment steps
- [x] `presentation/` kit complete (`presentation_outline.md`, `demo_script.md`, `judge_questions.md`, `project_summary.md`, `submission_checklist.md`)
- [ ] Initialize standalone Git repository inside `RetailGuard-AI/` (parent `C:\Users\avira` is an unrelated repo — do not commit/push there) and push to your `RetailGuard-AI` GitHub remote after review
- [ ] Optional: Perform interactive visual check in your local browser at `http://localhost:8501`
