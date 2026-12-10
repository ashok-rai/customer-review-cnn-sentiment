.PHONY: check tables derive report reproduce

PYTHON ?= python

check:
	$(PYTHON) scripts/validate_results.py

tables:
	$(PYTHON) scripts/print_tables.py

derive:
	$(PYTHON) scripts/build_summary_metrics.py
	$(PYTHON) scripts/make_seed_stability_summary.py
	$(PYTHON) scripts/plot_word2vec_paired_runs.py

report:
	pandoc report/REPORT.md \
		--from markdown \
		--pdf-engine=xelatex \
		--resource-path=.:report \
		-o report/customer_review_cnn_report.pdf

reproduce:
	@echo "This runs the full training notebook and rewrites results/figures."
	@echo "Expected runtime: roughly 45-60 minutes before the word2vec sections; use GPU/Colab for sections 16-17."
	jupyter nbconvert --to notebook --execute --inplace notebooks/customer_review.ipynb
