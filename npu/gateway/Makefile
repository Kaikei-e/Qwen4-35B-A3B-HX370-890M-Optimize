CXX := g++
CXXFLAGS := -std=c++17 -O3 -Wall -Wextra -Werror -pthread
LDFLAGS := -pthread
HEADERS := http_client.hpp mini_json.hpp sha256.hpp text_utils.hpp line_diff.hpp state_store.hpp pruner.hpp reasoning_watch.hpp

.PHONY: all test clean

all: npu_hybrid_gateway test_gateway

npu_hybrid_gateway: gateway.cpp $(HEADERS)
	$(CXX) $(CXXFLAGS) -o $@ gateway.cpp $(LDFLAGS)

test_gateway: test_gateway.cpp $(HEADERS)
	$(CXX) $(CXXFLAGS) -o $@ test_gateway.cpp $(LDFLAGS)

test: npu_hybrid_gateway test_gateway
	./test_gateway

clean:
	rm -f npu_hybrid_gateway test_gateway
