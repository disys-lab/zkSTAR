REGULATOR_IMAGE=anon2025dpeval/zkpregulator:latest
UTILITY_IMAGE=anon2025dpeval/zkputility:latest
PLATFORM=linux/amd64

.PHONY: all
all: build

.PHONY: build
build: build-regulator build-utility

.PHONY: build-regulator
build-regulator:
	docker buildx build --file Dockerfile.regulator --platform $(PLATFORM) --tag $(REGULATOR_IMAGE) .

.PHONY: build-utility
build-utility:
	docker buildx build --file Dockerfile.pyslim.utility --platform $(PLATFORM) --tag $(UTILITY_IMAGE) .

.PHONY: push
push: push-regulator push-utility

.PHONY: push-regulator
push-regulator:
	docker push $(REGULATOR_IMAGE)

.PHONY: push-utility
push-utility:
	docker push $(UTILITY_IMAGE)

.PHONY: clean
clean:
	-docker rmi $(REGULATOR_IMAGE) || true
	-docker rmi $(UTILITY_IMAGE) || true
