CXX := g++
CXXFLAGS := -std=c++17 -O3 -Wall -Wextra -Werror -pthread
LDFLAGS := -pthread

.PHONY: all test clean

all: npu_hybrid_gateway test_gateway

npu_hybrid_gateway: gateway.cpp pruner.hpp http_client.hpp mini_json.hpp sha256.hpp
	$(CXX) $(CXXFLAGS) -o $@ gateway.cpp $(LDFLAGS)

test_gateway: test_gateway.cpp http_client.hpp pruner.hpp mini_json.hpp sha256.hpp
	$(CXX) $(CXXFLAGS) -o $@ test_gateway.cpp $(LDFLAGS)

test: test_gateway
	./test_gateway

clean:
	rm -f npu_hybrid_gateway test_gateway
