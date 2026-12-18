FLINK ?= game/updata/_flink
JOBS ?=

.PHONY: convert test

convert:
	dptool convert --output-format-model blend $(FLINK) $(FLINK) $(if $(JOBS),--jobs $(JOBS),)

test:
	python -m pytest
