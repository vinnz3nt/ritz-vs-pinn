# Makefile for regenerating the figures from the plotting scripts.
#
#   make figures              run every scripts/plotting/*.py, keep going past failures,
#                             then list the scripts that failed
#   make <script name>        run one script, e.g. make beta_study_plot
#   make list                 show the scripts `make figures` runs
#
# Scripts are run from the repository root with the project's virtualenv, so
# relative paths and `ritz_vs_pinn` imports behave as when run by hand.

ROOT    := $(abspath $(dir $(lastword $(MAKEFILE_LIST)))/../..)
PY      := $(ROOT)/.venv/bin/python
HERE    := scripts/plotting
SCRIPTS := $(sort $(notdir $(wildcard $(ROOT)/$(HERE)/*.py)))
NAMES   := $(basename $(SCRIPTS))

# Draw off-screen: no windows pop up and it works over ssh.
export MPLBACKEND := Agg

.DEFAULT_GOAL := help

## help: Show this help message
.PHONY: help
help:
	@echo "Available targets:"
	@grep -E '^## ' $(MAKEFILE_LIST) | sed 's/## /  /'

## figures: Run every plotting script; report the ones that fail
.PHONY: figures
figures:
	@cd "$(ROOT)" && failed=""; \
	for name in $(NAMES); do \
		echo "==> $$name"; \
		"$(PY)" "$(HERE)/$$name.py" || failed="$$failed $$name"; \
	done; \
	if [ -n "$$failed" ]; then \
		echo ""; echo "Failed:$$failed"; exit 1; \
	else \
		echo ""; echo "All $(words $(NAMES)) plotting scripts finished."; \
	fi

## list: Show the plotting scripts that `make figures` runs
.PHONY: list
list:
	@printf '  %s\n' $(NAMES)

## <script name>: Run a single plotting script, e.g. make beta_study_plot
.PHONY: $(NAMES)
$(NAMES):
	cd "$(ROOT)" && "$(PY)" "$(HERE)/$@.py"
