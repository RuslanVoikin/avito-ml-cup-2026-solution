# Solution 3 from the raw data (README.md). Paths: AVITO_DATA, AVITO_WORK, card: GPU (scripts/common.sh), e.g.
#   make AVITO_DATA=/data/competition AVITO_WORK=/data/avito-hivaze trial
.PHONY: help env features teachers students polish export all trial dry-run

help:        ## this list
	@grep -E '^[a-z-]+:.*##' $(MAKEFILE_LIST) | sed 's/:.*##/\t/' | expand -t 14

env:         ## step 0: the two environments and the open solution with our changes
	bash scripts/00_env.sh

features:    ## steps 1-2: our f5 columns and the inputs of the open solution (CPU)
	bash scripts/01_f5_columns.sh && bash scripts/02_features.sh

teachers:    ## step 3: 4 teachers, 2 averaged teachers
	bash scripts/03_teachers.sh

students:    ## step 4: 8 students
	bash scripts/04_students.sh

polish:      ## step 5: the polish of the 8 students
	bash scripts/05_polish.sh

export:      ## step 6: 16 prediction files for the blend
	bash scripts/06_export.sh

all:         ## everything from scratch (more than a day on one card)
	bash scripts/run_all.sh

trial:       ## a check of every step on a quarter of train, very short training
	TRIAL=1 bash scripts/run_all.sh

dry-run:     ## print the steps without running them
	@DRY_RUN=1 bash scripts/run_all.sh
