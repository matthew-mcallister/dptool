FLINK ?= game/updata/_flink
JOBS ?=

.PHONY: convert test

convert:
	python -m dptool.cli convert --output-format-model blend $(FLINK) $(FLINK) $(if $(JOBS),--jobs $(JOBS),)

test:
	python -m pytest
