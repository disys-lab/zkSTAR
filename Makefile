REGULATOR_IMAGE=anon2025dpeval/zkpregulator:latest
UTILITY_IMAGE=anon2025dpeval/zkputility:latest
STATS_LOGGER_IMAGE=anon2025dpeval/zkpstatslogger:latest

GHCR_REGISTRY=ghcr.io/disys-lab
GHCR_REGULATOR_IMAGE=$(GHCR_REGISTRY)/zkstar/regulator:latest
GHCR_UTILITY_IMAGE=$(GHCR_REGISTRY)/zkstar/utility:latest
GHCR_STATS_LOGGER_IMAGE=$(GHCR_REGISTRY)/zkstar/statslogger:latest

PLATFORM=linux/amd64
SRS_SRC=$(HOME)/.ezkl/srs/kzg20.srs
SRS_DST=kzg20.srs

.PHONY: all
all: build

.PHONY: copy-srs
copy-srs:
	cp $(SRS_SRC) $(SRS_DST)

.PHONY: build
build: copy-srs build-regulator build-utility build-statslogger

.PHONY: build-regulator
build-regulator:
	docker buildx build --file Dockerfile.regulator --platform $(PLATFORM) \
		--tag $(REGULATOR_IMAGE) \
		--tag $(GHCR_REGULATOR_IMAGE) .

.PHONY: build-utility
build-utility:
	docker buildx build --file Dockerfile.pyslim.utility --platform $(PLATFORM) \
		--tag $(UTILITY_IMAGE) \
		--tag $(GHCR_UTILITY_IMAGE) .

.PHONY: build-statslogger
build-statslogger:
	docker buildx build --file Dockerfile.pyslim.statslogger --platform $(PLATFORM) \
		--tag $(STATS_LOGGER_IMAGE) \
		--tag $(GHCR_STATS_LOGGER_IMAGE) .

.PHONY: push
push: push-regulator push-utility push-statslogger

.PHONY: push-regulator
push-regulator:
	#docker push $(REGULATOR_IMAGE)
	docker push $(GHCR_REGULATOR_IMAGE)

.PHONY: push-utility
push-utility:
	#docker push $(UTILITY_IMAGE)
	docker push $(GHCR_UTILITY_IMAGE)

.PHONY: push-statslogger
push-statslogger:
	#docker push $(STATS_LOGGER_IMAGE)
	docker push $(GHCR_STATS_LOGGER_IMAGE)

.PHONY: clean
clean:
	-docker rmi $(REGULATOR_IMAGE) || true
	-docker rmi $(UTILITY_IMAGE) || true
	-docker rmi $(STATS_LOGGER_IMAGE) || true
	-docker rmi $(GHCR_REGULATOR_IMAGE) || true
	-docker rmi $(GHCR_UTILITY_IMAGE) || true
	-docker rmi $(GHCR_STATS_LOGGER_IMAGE) || true
