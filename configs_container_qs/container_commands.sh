!/bin/bash
#
#./zkstarctl.sh utility-setup --dataset hai --config scale_DVAL1/scale12 && \
# ./zkstarctl.sh utility-setup --dataset hai --config scale_DVAL8/scale12 && \
# ./zkstarctl.sh utility-setup --dataset hai --config scale_DVAL16/scale12

./zkstarctl.sh clean &&\
./zkstarctl.sh utility-stats-logger --dataset hai &&\
./zkstarctl.sh utility-gen-witness --dataset hai --config scale_DVAL1/scale12 &&\
CONTAINER_NAME=utility-setup UTILITY_IP="localhost" UTILITY_STATS_LOGGER_PORT="6003" docker compose up utility-metrics-snapshot -d
./zkstarctl.sh clean

./zkstarctl.sh clean &&\
./zkstarctl.sh utility-stats-logger --dataset hai &&\
./zkstarctl.sh utility-gen-witness --dataset hai --config scale_DVAL8/scale12 &&\
CONTAINER_NAME=utility-setup UTILITY_IP="localhost" UTILITY_STATS_LOGGER_PORT="6003" docker compose up utility-metrics-snapshot -d
./zkstarctl.sh clean

./zkstarctl.sh clean &&\
./zkstarctl.sh utility-stats-logger --dataset hai &&\
./zkstarctl.sh utility-gen-witness --dataset hai --config scale_DVAL16/scale12 &&\
CONTAINER_NAME=utility-setup UTILITY_IP="localhost" UTILITY_STATS_LOGGER_PORT="6003" docker compose up utility-metrics-snapshot -d
./zkstarctl.sh clean

#hai prover
./zkstarctl.sh clean &&\
./zkstarctl.sh utility-stats-logger --dataset hai &&\
./zkstarctl.sh utility-prover --dataset hai --config scale_DVAL1/scale12 &&\
./zkstarctl.sh regulator --dataset hai --config scale_DVAL1/scale12 --proof-type prediction --time-instance 4 --verify-proof yes &&\
./zkstarctl.sh clean

./zkstarctl.sh clean &&\
./zkstarctl.sh utility-stats-logger --dataset hai &&\
./zkstarctl.sh utility-prover --dataset hai --config scale_DVAL8/scale12 &&\
./zkstarctl.sh regulator --dataset hai --config scale_DVAL8/scale12 --proof-type prediction --time-instance 4 --verify-proof yes &&\
./zkstarctl.sh clean

./zkstarctl.sh clean &&\
./zkstarctl.sh utility-stats-logger --dataset hai &&\
./zkstarctl.sh utility-prover --dataset hai --config scale_DVAL16/scale12 &&\
./zkstarctl.sh regulator --dataset hai --config scale_DVAL16/scale12 --proof-type prediction --time-instance 4 --verify-proof yes &&\
./zkstarctl.sh clean

./zkstarctl.sh clean &&\
./zkstarctl.sh utility-stats-logger --dataset hai &&\
./zkstarctl.sh utility-prover --dataset hai --config scale_DVAL16/scale12 &&\
./zkstarctl.sh regulator --dataset hai --config scale_DVAL16/scale12 --proof-type hypothesis --time-instance 4 --verify-proof yes &&\
./zkstarctl.sh clean

#ornl ps
./zkstarctl.sh utility-setup --dataset ornl-ps --config scale_DVAL1/scale12 && \
 ./zkstarctl.sh utility-setup --dataset ornl-ps --config scale_DVAL8/scale12 && \
 ./zkstarctl.sh utility-setup --dataset ornl-ps --config scale_DVAL16/scale12


./zkstarctl.sh clean &&\
./zkstarctl.sh utility-stats-logger --dataset ornl-ps &&\
./zkstarctl.sh utility-gen-witness --dataset ornl-ps --config scale_DVAL1/scale12 &&\
CONTAINER_NAME=utility-setup UTILITY_IP="localhost" UTILITY_STATS_LOGGER_PORT="6003" docker compose up utility-metrics-snapshot -d
./zkstarctl.sh clean

./zkstarctl.sh clean &&\
./zkstarctl.sh utility-stats-logger --dataset ornl-ps &&\
./zkstarctl.sh utility-gen-witness --dataset ornl-ps --config scale_DVAL8/scale12 &&\
CONTAINER_NAME=utility-setup UTILITY_IP="localhost" UTILITY_STATS_LOGGER_PORT="6003" docker compose up utility-metrics-snapshot -d
./zkstarctl.sh clean

./zkstarctl.sh clean &&\
./zkstarctl.sh utility-stats-logger --dataset ornl-ps &&\
./zkstarctl.sh utility-gen-witness --dataset ornl-ps --config scale_DVAL16/scale12 &&\
CONTAINER_NAME=utility-setup UTILITY_IP="localhost" UTILITY_STATS_LOGGER_PORT="6003" docker compose up utility-metrics-snapshot -d
./zkstarctl.sh clean

#ornl prover
./zkstarctl.sh clean &&\
./zkstarctl.sh utility-stats-logger --dataset ornl-ps &&\
./zkstarctl.sh utility-prover --dataset ornl-ps --config scale_DVAL1/scale12 &&\
./zkstarctl.sh regulator --dataset ornl-ps --config scale_DVAL1/scale12 --proof-type prediction --time-instance 4 --verify-proof yes &&\
./zkstarctl.sh clean

./zkstarctl.sh clean &&\
./zkstarctl.sh utility-stats-logger --dataset ornl-ps &&\
./zkstarctl.sh utility-prover --dataset ornl-ps --config scale_DVAL8/scale12 &&\
./zkstarctl.sh regulator --dataset ornl-ps --config scale_DVAL8/scale12 --proof-type prediction --time-instance 4 --verify-proof yes &&\
./zkstarctl.sh clean

./zkstarctl.sh clean &&\
./zkstarctl.sh utility-stats-logger --dataset ornl-ps &&\
./zkstarctl.sh utility-prover --dataset ornl-ps --config scale_DVAL16/scale12 &&\
./zkstarctl.sh regulator --dataset ornl-ps --config scale_DVAL16/scale12 --proof-type prediction --time-instance 4 --verify-proof yes &&\
./zkstarctl.sh clean

./zkstarctl.sh clean &&\
./zkstarctl.sh utility-stats-logger --dataset ornl-ps &&\
./zkstarctl.sh utility-prover --dataset ornl-ps --config scale_DVAL16/scale12 &&\
./zkstarctl.sh regulator --dataset ornl-ps --config scale_DVAL16/scale12 --proof-type hypothesis --time-instance 4 --verify-proof yes &&\
./zkstarctl.sh clean