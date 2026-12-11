# RetailGuard AI — Submission Checklist

- [x] Phase 1 pipeline verified (`python src/run_pipeline.py`)
- [x] Phases 2 & 3 pipeline verified (`python src/run_advanced.py --phase all --forecast`)
- [x] Compact cloud Parquet artifacts generated (`data/cloud/stress_scenario_features.parquet`, `data/cloud/customer_daily_purchases.parquet`)
- [x] All backend & frontend automated tests passing (`21/21`: `test_core_logic.py` 5/5, `test_decision_engine.py` 6/6, `test_business_intelligence.py` 3/3, `test_frontend.py` 7/7)
- [x] Zero `use_container_width` deprecation warnings
- [x] `app.py` launches cleanly (`python -m streamlit run app.py`)
- [x] `.gitignore` excludes `.venv/`, `.env`, `.streamlit/secrets.toml`, `online_retail_II (2)/`, and large binary caches (`data/processed/*.pkl`, `data/processed/*.parquet`)
- [x] `README.md`, `DEVLOG.md`, `documentation/qa_report.md`, and `documentation/architecture.md` finalized
- [x] `presentation/` kit complete (`presentation_outline.md`, `demo_script.md`, `judge_questions.md`, `project_summary.md`, `submission_checklist.md`)
- [ ] Commit and push updated files to `Aviral2406/RetailGuard-AI` (`main`) after reviewing `git status`
- [ ] Verify deployed Streamlit Community Cloud app URL in browser
