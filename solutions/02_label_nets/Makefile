# Avito ML Cup 2026: short commands for the scripts in scripts/ (README.md, section 5).
# Paths: AVITO_DATA, AVITO_CACHE, AVITO_VALIDATION (scripts/common.sh), e.g.
#   make AVITO_DATA=/data/competition from-weights
# Every step skips finished models, so any target can be restarted after an interruption.

PY ?= $(if $(wildcard .venv/bin/python),$(CURDIR)/.venv/bin/python,python)
export PY

.PHONY: help env check caches teacher teacher-weights students folds blend from-weights all all-teacher-weights dry-run

help:            ## this list
	@grep -E '^[a-z-]+:.*##' $(MAKEFILE_LIST) | sed 's/:.*##/\t/' | expand -t 22

env:             ## Python 3.11 environment in .venv from requirements.txt (needs uv)
	uv venv --python 3.11 .venv
	uv pip install --python .venv/bin/python -r requirements.txt

check:           ## md5 of the code files
	md5sum -c --quiet MD5SUMS.txt && echo "MD5SUMS: all files OK"

caches:          ## step 1: feature caches from the raw data (~1.5 h)
	bash scripts/01_caches.sh

teacher:         ## step 2: train the 8 teacher seeds and average them (~19 h)
	bash scripts/02_teacher.sh train

teacher-weights: ## step 2 from the teacher weights (~46 min; needs weights-teacher/, not in this repository)
	bash scripts/02_teacher.sh weights

students:        ## step 3: the 9 students and their val fine-tune
	bash scripts/03_students.sh

folds:           ## step 4: the 5 fold models
	bash scripts/04_folds.sh

blend:           ## step 5: blend of the 14 test files -> submission/*.rebuilt.parquet (~2 min)
	bash scripts/05_blend.sh

from-weights:    ## A: caches + prediction of the 14 models + blend (~1.5 h + 10 min; needs weights/, not in this repository)
	@test -d weights || { echo "missing: weights/ (the weights are not part of this code repository, see README.md)"; exit 1; }
	bash scripts/01_caches.sh
	bash scripts/from_weights.sh

all:             ## B: everything from scratch, the teacher too (~72 h)
	bash scripts/run_all.sh

all-teacher-weights: ## B': from scratch, the teacher from its weights (~54 h; needs weights-teacher/, not in this repository)
	TEACHER=weights bash scripts/run_all.sh

dry-run:         ## print the training commands of steps 2-4 without running them
	@DRY_RUN=1 bash scripts/02_teacher.sh train; DRY_RUN=1 bash scripts/03_students.sh; DRY_RUN=1 bash scripts/04_folds.sh
