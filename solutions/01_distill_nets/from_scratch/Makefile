# Solution 1 from the raw data (README.md). Paths: PART1_DIR, AVITO_DATA, AVITO_WORK, cards: GPUS (common.sh), e.g.
#   make PART1_DIR=/data/avito_archive AVITO_DATA=/data/competition AVITO_WORK=/data/avito-distill trial
export
.PHONY: help env data item2vec tables teacher15 teacher16 f5-teachers nets polish trees export-blend all all-item2vec all-scratch trial trial-item2vec trial-scratch dry-run dry-run-scratch

help:          ## this list
	@grep -E '^[a-z0-9-]+:.*##' $(MAKEFILE_LIST) | sed 's/:.*##/\t/' | expand -t 18

env:           ## step 0: the environment and the two inputs from the archive
	bash 00_env.sh

data:          ## step 1: compact arrays, f5 columns, features of the blend (CPU)
	bash 01_data.sh

item2vec:      ## option, before step 2: train the item2vec model instead of taking the stored one (CPU); the next steps use it
	I2V_MODEL=rebuild bash 02a_item2vec.sh

tables:        ## step 2: audience vectors and vector tables (CPU)
	bash 02_tables.sh

teacher15:     ## option, before step 3: train the 52 networks behind teacher 15 instead of taking its scores (7.5-8 days on one RTX 4090)
	TEACHER15=rebuild bash 03a_teacher15.sh

teacher16:     ## step 3: three networks and their average, teacher 16
	bash 03_teacher16.sh

f5-teachers:   ## step 4: the f5 terms and three teachers with them (CPU)
	bash 04_f5_teachers.sh

nets:          ## step 5: 24 base networks
	bash 05_nets.sh

polish:        ## step 6: 36 polished networks
	bash 06_polish.sh

trees:         ## step 7: three LightGBM models (CPU)
	bash 07_trees.sh

export-blend:  ## step 8: the folder for the blend and the comparison with the archive
	bash 08_export.sh

all:           ## all steps, teacher 15 and item2vec from the archive (about 5-7 days on one RTX 4090)
	bash run_all.sh

all-item2vec:  ## the same with a newly trained item2vec model (the stored item2vec model is not needed)
	I2V_MODEL=rebuild bash run_all.sh

all-scratch:   ## everything with nothing from the archive: item2vec and teacher 15 are trained too (13-15 days on one RTX 4090)
	I2V_MODEL=rebuild TEACHER15=rebuild bash run_all.sh

trial-scratch: ## a check of all-scratch on 1/64 of train, half a minute of training per network
	TRIAL=1 I2V_MODEL=rebuild TEACHER15=rebuild bash run_all.sh

trial-item2vec: ## the trial with a newly trained item2vec model
	TRIAL=1 I2V_MODEL=rebuild bash run_all.sh

trial:         ## a check of every step on an eighth of train, half a minute of training per network
	TRIAL=1 bash run_all.sh

dry-run:       ## print the steps of `make all` without running them
	@DRY_RUN=1 bash run_all.sh

dry-run-scratch: ## print the steps of `make all-scratch` (item2vec and teacher 15 are trained too)
	@DRY_RUN=1 I2V_MODEL=rebuild TEACHER15=rebuild bash run_all.sh
