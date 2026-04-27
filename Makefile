.PHONY: verify compile ri-check

verify:
	python scripts/verify_manuscript_artifacts.py

compile:
	python -m compileall foodbio scripts code/1_ri_worker.py code/2_gemini_assayclassifiaciotn0001.py code/5_boltz2.py

ri-check:
	python scripts/section_01_ri_annotation.py verify-supplement
