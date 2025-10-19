
TRGS = pagerank pagerank_lock pagerank_regroup

LIBS += -lpthread -lrt

CXXFLAGS = -g --std=c++0x -O3
CXXFLAGS += -Wall -Werror

all: $(TRGS)

pagerank: pagerank.cc
pagerank_lock: pagerank_lock.cc
pagerank_regroup: pagerank_regroup.cc
pagerank_prefetch: pagerank_prefetch.cc

clean:
	rm -f $(TRGS) *.o *.dot
	rm -f file.txt

%: %.cc ;
	$(CXX) $(CXXFLAGS) $< -o $@ $(LIBS)


