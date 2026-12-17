FLINK ?= game/updata/_flink
JOBS ?=

.PHONY: convert test

convert:
	dptool convert $(FLINK) $(FLINK) $(if $(JOBS),--jobs $(JOBS),)

test:
	python -m pytest
