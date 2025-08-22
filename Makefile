REGULATOR_IMAGE=anon2025dpeval/zkpregulator:latest
UTILITY_IMAGE=anon2025dpeval/zkputility:latest
STATS_LOGGER_IMAGE=anon2025dpeval/zkpstatslogger:latest
PLATFORM=linux/amd64

.PHONY: all
all: build

.PHONY: build
build: build-regulator build-utility build-statslogger

.PHONY: build-regulator
build-regulator:
	docker buildx build --file Dockerfile.regulator --platform $(PLATFORM) --tag $(REGULATOR_IMAGE) .

.PHONY: build-utility
build-utility:
	docker buildx build --file Dockerfile.pyslim.utility --platform $(PLATFORM) --tag $(UTILITY_IMAGE) .

.PHONY: build-statslogger
build-statslogger:
	docker buildx build --file Dockerfile.pyslim.statslogger --platform $(PLATFORM) --tag $(STATS_LOGGER_IMAGE) .

.PHONY: push
push: push-regulator push-utility push-statslogger

.PHONY: push-regulator
push-regulator:
	docker push $(REGULATOR_IMAGE)

.PHONY: push-utility
push-utility:
	docker push $(UTILITY_IMAGE)

.PHONY: push-statslogger
push-statslogger:
	docker push $(STATS_LOGGER_IMAGE)

.PHONY: clean
clean:
	-docker rmi $(REGULATOR_IMAGE) || true
	-docker rmi $(UTILITY_IMAGE) || true
