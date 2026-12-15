# Avito ML Cup 2026, team solution: short commands (README.md).
# Every solution has its own instructions in solutions/<NN>_*/; this file calls them with short commands and runs the team blend.

PYB ?= $(CURDIR)/.venv-blend/bin/python

.PHONY: help env-blend blend blend-scratch label-nets-env label-nets-from-weights label-nets-all distill-trial distill-all distill-trial-scratch distill-all-scratch hivaze-trial hivaze-all block096-env block096-dry-run block096-all check doctor doctor-blend

help:                    ## this list
	@grep -E '^[a-z0-9-]+:.*##' $(MAKEFILE_LIST) | sed 's/:.*##/\t/' | expand -t 26

doctor:                  ## what this machine has and what the solutions need (AVITO_DATA); changes nothing
	@bash check_setup.sh

doctor-blend:            ## the same only for `make blend`: no data and no video card needed
	@BLEND=1 bash check_setup.sh

env-blend:               ## Python 3.12 environment of the blend (the versions of solution 1) in .venv-blend (uv, or python3.12 -m venv)
	@if command -v uv >/dev/null 2>&1; then \
	  uv venv --python 3.12 .venv-blend && uv pip install --python .venv-blend/bin/python click==8.5.1 -e solutions/01_distill_nets; \
	else \
	  python3.12 -m venv .venv-blend && .venv-blend/bin/pip install click==8.5.1 -e solutions/01_distill_nets; \
	fi
	.venv-blend/bin/python -c "import avito, click, numpy, polars; print('env-blend OK: numpy', numpy.__version__, 'polars', polars.__version__)"

blend:                   ## the team blend -> blend/repro_out/level1/finals (run blend/link_inputs.sh first)
	PY=$(PYB) bash blend/repro/level1_finals.sh

blend-scratch:           ## the blend without the archive of part 1, from the four rebuilt solutions (AVITO_DATA, DISTILL_RUNS, HIVAZE_RUNS) -> blend/repro_out/scratch/finals
	bash blend/link_inputs.sh "" "$(LABEL_NETS_FILE)" "$(BLOCK096_FILE)"
	OUT=repro_out/scratch PY=$(PYB) bash blend/repro/level1_finals.sh

label-nets-env:          ## environment of solution 2
	$(MAKE) -C solutions/02_label_nets env

label-nets-from-weights: ## solution 2 from its weights (~1.5 h; needs solutions/02_label_nets/weights, not in this repository): -> solutions/02_label_nets/submission/*.rebuilt.parquet
	$(MAKE) -C solutions/02_label_nets from-weights

label-nets-all:          ## solution 2 from scratch (~72 h)
	$(MAKE) -C solutions/02_label_nets all

distill-trial:           ## solution 1: a check of every step on an eighth of train (PART1_DIR, AVITO_DATA, AVITO_WORK)
	$(MAKE) -C solutions/01_distill_nets/from_scratch trial

distill-all:             ## solution 1 from the raw data, teacher 15 and item2vec from the archive (5-7 days on one RTX 4090)
	$(MAKE) -C solutions/01_distill_nets/from_scratch all

distill-trial-scratch:   ## solution 1: a check of distill-all-scratch on 1/64 of train (AVITO_DATA, AVITO_WORK)
	$(MAKE) -C solutions/01_distill_nets/from_scratch trial-scratch

distill-all-scratch:     ## solution 1 from the raw data only, teacher 15 and item2vec are trained too (13-15 days on one RTX 4090)
	$(MAKE) -C solutions/01_distill_nets/from_scratch all-scratch

hivaze-trial:            ## solution 3: a check of every step on a quarter of train (AVITO_DATA, AVITO_WORK)
	$(MAKE) -C solutions/03_hivaze_students trial

hivaze-all:              ## solution 3 from scratch (more than a day on one card)
	$(MAKE) -C solutions/03_hivaze_students all

block096-env:            ## environment of solution 4 and links to the data (AVITO_DATA)
	bash solutions/04_block096/setup.sh

block096-dry-run:        ## solution 4: print the commands of all stages
	DRY_RUN=1 bash solutions/04_block096/run_all.sh

block096-all:            ## solution 4 from scratch (~2.6 days, 121 GB of RAM)
	bash solutions/04_block096/run_all.sh

check:                   ## md5 of the code files of solution 2
	$(MAKE) -C solutions/02_label_nets check
